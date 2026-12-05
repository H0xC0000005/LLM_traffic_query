"""Outcome-independent full formation using the ordinary shared orchestrators.

This module has no learner, score controller, parent extractor or dataset access.
Historical case outcomes are admitted only by the explicitly selected variant.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import yaml

from .io_utils import load_yaml
from .llm import LLMClient, OpenAIResponsesClient
from .models import LLMResult
from .orchestrator import TopicFormationOrchestrator
from .phase3_orchestrator import Phase3Orchestrator
from .topic_to_code_orchestrator import TopicToCodeOrchestrator


VARIANTS = ("ordinary", "contrast", "semantic_cases", "outcome_cases")
COMMON_CASE_FIELDS = (
    "case_id", "task_family", "recipient_meanings", "observation_conditions",
    "proposed_relationship", "realization",
)
ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "laststand.full-formation.v1"


def file_record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _write_yaml(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        yaml.safe_dump(value, stream, sort_keys=False, allow_unicode=True)


def case_view(bank, *, outcomes):
    """Matched case identities/order with a narrow explicit outcome admission."""
    if not isinstance(bank, dict) or not isinstance(bank.get("cases"), list):
        raise ValueError("A case bank must contain a cases list")
    cases = []
    seen = set()
    for case in bank["cases"]:
        if not isinstance(case, dict) or any(key not in case for key in COMMON_CASE_FIELDS):
            raise ValueError("Every case must supply the declared common case fields")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("Case identities must be unique nonempty strings")
        seen.add(case_id)
        item = {key: deepcopy(case[key]) for key in COMMON_CASE_FIELDS}
        if outcomes:
            if not isinstance(case.get("outcome"), dict):
                raise ValueError("Outcome-informed cases require an outcome mapping")
            item["outcome"] = deepcopy(case["outcome"])
        cases.append(item)
    if not cases:
        raise ValueError("The frozen case bank cannot be empty")
    return {"schema_version": "laststand.matched-case-view.v1",
            "cutoff_utc": bank.get("cutoff_utc"), "outcomes_admitted": bool(outcomes),
            "cases": cases}


def prepare_inputs(task_path, template_path, variant, *, case_bank_path=None):
    if variant not in VARIANTS:
        raise ValueError("Unknown formation variant")
    task = deepcopy(load_yaml(Path(task_path)))
    templates = deepcopy(load_yaml(Path(template_path)))
    variables = task["variables"]
    if task.get("task_id") != "semanticurban_point_classification":
        raise ValueError("This qualified profile is for SemanticUrban only")
    shared = """
Shared full-formation information and execution contract:
All task/scenario and baseline facts below are available before topic formation.
The baseline remains the 11 declared task features. There is no inherited expert
extractor or hand-selected rich recipient. Build a complete supplementary design.
Four experts each supply one to four scalar outputs, at most four per expert and
at most sixteen supplementary columns in the assembled extractor. Prefer a compact
interpretable measurement over several nearly identical encodings. Do not return
the baseline columns as expert columns. The output budget is common to all arms.
Only admitted observations and task knowledge may guide this run. No current
labels, learner scores, predictions, residuals or learner internals are supplied.
Ordinary planning and the single statistical correction do not certify utility.
Keep cache state scene-local, query-order/chunk invariant and observation-only.
"""
    original_general = variables["general_prior"]
    variables["general_prior"] = (
        original_general + "\n" + shared + "\nScenario facts:\n" + variables["scenario_prior"]
        + "\nFull input and baseline specification:\n" + variables["scenario_instance"])
    variables["feature_plan_prior"] += (
        "\nCommon output allowance: one to four scalar outputs for this expert; never exceed four. "
        "For every output explicitly state meaning, units, reference/support, fallback and cache dependencies. "
        "Sensible meanings and healthy distributions are not a guarantee of learned usefulness.")
    variables["expert_code_synthesis_prior"] += (
        "\nReturn at most four scalar output columns for this expert, preserving its declared outputs. "
        "Avoid unbounded all-query-by-all-context allocations; use finite query batches. "
        "A scene cache must be valid for arbitrary later query subsets from that same scene.")
    variables["assembler_prior"] += (
        "\nThe complete supplementary extractor has four responsible expert blocks and at most sixteen columns. "
        "Do not append any previously generated or manually selected expert feature collection.")
    admitted_cases = None
    if variant in {"semantic_cases", "outcome_cases"}:
        if case_bank_path is None:
            raise ValueError("The case variant requires a frozen case bank")
        bank = json.loads(Path(case_bank_path).read_text(encoding="utf-8-sig"))
        admitted_cases = case_view(bank, outcomes=variant == "outcome_cases")
        variables["general_prior"] += (
            "\nFrozen experience from earlier development episodes follows. These are historical cases, "
            "not results for this new extractor. Reason about conditions and applicability; do not assume "
            "that a past formula will help merely because it helped another recipient. "
            "The same case identities and common descriptions are used in both case variants.\n"
            + yaml.safe_dump(admitted_cases, sort_keys=False, allow_unicode=True))
    if variant != "ordinary":
        expert = templates["templates"]["expert"]
        expert["propose_topic"]["messages"][-1]["content"] = """You are one of four experts in {{ task_name }} feature design.
{{ general_prior }}
Choose one atomic semantic relationship worth exposing in this scenario. Consider
which task-relevant distinction the baseline leaves implicit or cannot observe
locally, and which admitted observations could make that distinction explicit.
Choose from a couple of plausible relationships using those reasons rather than
randomly maximizing topic difference. Remain peer-sized and avoid absorbing
several separable topics. Different semantics alone do not imply utility.
Return exactly one YAML document:
aspect: "<atomic relationship name>"
aspect_summary: |
  <within 100 words: the relevant distinction, plausible surplus over the baseline,
  and what observable reference or support makes this relationship meaningful>
"""
        contrast = """
Contrast-guided realization for this variant:
Before committing to a measurement, identify the task-relevant relationship it
would expose beyond the declared baseline. Compare one plausible alternative
reference, context extent or encoding, and state the observations and assumptions
that support the selected realization. Prefer an honestly measured descriptive
quantity when a stronger physical interpretation is unsupported. Do not claim
that information equivalence makes encodings equally learnable. Do not infer
downstream utility from semantic validity or feature distributions.
Include this additional field inside feature_plan:
  relationship_contrast:
    intended_distinction: "<relationship the baseline leaves implicit>"
    alternative_realization: "<meaningful alternative reference or encoding>"
    choice_and_support: "<why the selected realization is supported by admitted observations>"
    remaining_uncertainty: "<what is not settled before learner evaluation>"
"""
        expert["apply_topic_to_scenario"]["messages"][-1]["content"] += "\n" + contrast
        for name in ("refine_topic", "switch_topic"):
            expert[name]["messages"][-1]["content"] += (
                "\nFor this variant use the same contrast-guided relationship criterion as the initial "
                "proposal while respecting the judge's overlap constraints. Select by task relevance, "
                "plausible baseline surplus and observation support rather than by random choice alone.")
    return task, templates, admitted_cases


class DurableClient(LLMClient):
    """Record every transport and replay exact successful requests after interruption.

    Replaying an interrupted run uses a new output directory, with a prior trace
    as the explicit source. Uncertain failed transports are never retried here.
    """
    def __init__(self, client, directory, *, replay_directory=None, allow_uncertain_retry=False):
        self.client = client
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.replay_directory = Path(replay_directory) if replay_directory else None
        self.allow_uncertain_retry = bool(allow_uncertain_retry)
        self.count = 0
        self.live_calls = 0
        self.replayed_calls = 0

    def generate(self, messages, *, tools=None):
        from time import perf_counter
        self.count += 1
        stem = f"{self.count:05d}"
        request = {"messages": [m.to_dict() for m in messages], "tools": tools,
                   "model": getattr(self.client, "model", None),
                   "reasoning": getattr(self.client, "reasoning", None),
                   "max_output_tokens": getattr(self.client, "max_output_tokens", None)}
        request_hash = sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        write_json(self.directory / (stem + "_request.json"), request | {"request_sha256": request_hash})
        old_request = self.replay_directory / (stem + "_request.json") if self.replay_directory else None
        old_response = self.replay_directory / (stem + "_response.json") if self.replay_directory else None
        old_failure = self.replay_directory / (stem + "_transport_failure.json") if self.replay_directory else None
        if old_request and old_request.exists() and old_response.exists():
            previous = json.loads(old_request.read_text(encoding="utf-8"))
            if previous.get("request_sha256") != request_hash:
                raise ValueError("Replay request differs from the frozen successful request")
            response = json.loads(old_response.read_text(encoding="utf-8"))
            if response.get("response_status") not in (None, "completed"):
                raise RuntimeError("The prior response is incomplete and cannot be replayed as a success")
            write_json(self.directory / (stem + "_response.json"), response | {
                "replayed_from": str(old_response.resolve())})
            self.replayed_calls += 1
            return LLMResult(text=response["text"], provider=response["provider"], model=response["model"])
        if old_failure and old_failure.exists() and not self.allow_uncertain_retry:
            raise RuntimeError("An uncertain prior transport requires an explicit retry decision")
        started = perf_counter()
        try:
            result = self.client.generate(messages, tools=tools)
        except Exception as error:
            write_json(self.directory / (stem + "_transport_failure.json"), {
                "error_type": type(error).__name__, "status_code": getattr(error, "status_code", None),
                "elapsed_seconds": perf_counter() - started})
            raise
        self.live_calls += 1
        usage = getattr(result.raw, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="json")
        status = getattr(result.raw, "status", None)
        write_json(self.directory / (stem + "_response.json"), {
            "text": result.text, "provider": result.provider, "model": result.model,
            "usage": usage, "response_status": status,
            "response_model": getattr(result.raw, "model", None),
            "elapsed_seconds": perf_counter() - started,
            "response_id": getattr(result.raw, "id", None),
            "explicit_retry_of": str(old_failure.resolve()) if old_failure and old_failure.exists() else None})
        if status not in (None, "completed"):
            raise RuntimeError("Provider did not complete the response; preserve this attempt")
        return result


def model_client(*, model="gpt-6.1-sol", max_output_tokens=32768, timeout=600):
    return OpenAIResponsesClient(model=model, model_meta="gpt5.1", reasoning_effort="high",
                                max_output_tokens=max_output_tokens,
                                request_timeout_seconds=timeout, api_max_retries=0, store=False)


def describe(variant, task_path, template_path, case_bank_path=None):
    task, templates, cases = prepare_inputs(task_path, template_path, variant, case_bank_path=case_bank_path)
    return {"schema_version": SCHEMA, "variant": variant, "task_id": task["task_id"],
            "task_source": file_record(task_path), "template_source": file_record(template_path),
            "case_bank_source": file_record(case_bank_path) if case_bank_path else None,
            "case_ids": [case["case_id"] for case in cases["cases"]] if cases else [],
            "historical_outcomes_admitted": variant == "outcome_cases",
            "current_task_outcomes_admitted": False, "base_columns": 11,
            "num_experts": 4, "maximum_outputs_per_expert": 4, "maximum_outputs": 16,
            "model": "gpt-6.1-sol", "reasoning_effort": "high", "max_output_tokens": 32768,
            "request_timeout_seconds": 600, "api_max_retries": 0,
            "feature_plan_web_search": True, "assembler_web_search": True}


def validate_mapping_allowance(path):
    mapping = load_yaml(Path(path))
    expected = {f"expert_{i:02d}" for i in range(1, 5)}
    widths = {}
    cursor = 0
    names = []
    if not isinstance(mapping, list):
        raise ValueError("The assembled mapping must be a list")
    for item in mapping:
        expert_id = item.get("expert_id")
        interval = item.get("feature_indices", {})
        start, end = interval.get("start"), interval.get("end")
        if type(start) is not int or type(end) is not int or start != cursor or end <= start:
            raise ValueError("The mapping must contain positive contiguous integer intervals")
        if len(item.get("feature_names", [])) != end - start:
            raise ValueError("The mapping names must match each interval width")
        widths[expert_id] = widths.get(expert_id, 0) + end - start
        names.extend(item["feature_names"])
        cursor = end
    if set(widths) != expected or any(width > 4 for width in widths.values()) or cursor > 16:
        raise ValueError("The complete design must contain four experts with at most four outputs each")
    if len(set(names)) != len(names):
        raise ValueError("Assembled feature names must be unique")
    return {"expert_widths": widths, "total_supplementary_columns": cursor}


def phase12(output, variant, task_path, template_path, *, case_bank_path=None,
            client=None, replay_directory=None, allow_uncertain_retry=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    task, templates, cases = prepare_inputs(task_path, template_path, variant, case_bank_path=case_bank_path)
    _write_yaml(output / "task_variables.yaml", task)
    _write_yaml(output / "prompt_templates.yaml", templates)
    if cases:
        write_json(output / "admitted_cases.json", cases)
    manifest = describe(variant, task_path, template_path, case_bank_path)
    manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["source_files"] = [file_record(path) for path in (
        Path(__file__), ROOT / "aprompt/orchestrator.py", ROOT / "aprompt/topic_to_code_orchestrator.py",
        ROOT / "aprompt/llm.py", ROOT / "aprompt/api_budget.py")]
    write_json(output / "FORMATION_MANIFEST.json", manifest)
    transport = DurableClient(client if client is not None else model_client(), output / "transport",
                              replay_directory=replay_directory, allow_uncertain_retry=allow_uncertain_retry)
    topics = TopicFormationOrchestrator(output / "prompt_templates.yaml", output / "task_variables.yaml",
                                       transport, output, num_experts=4, max_rounds=5,
                                       max_refine_count=1, interactive=False)
    topics.run()
    assembler = TopicToCodeOrchestrator(topics.experts, topics.template_store, topics.task_variables,
                                       transport, output, interactive=False, call_index=topics.call_index,
                                       enable_feature_plan_web_search=True,
                                       enable_assembler_web_search=True)
    assembler.run()
    allowance = validate_mapping_allowance(output / "expert_feature_mapping.yaml")
    write_json(output / "COMPLETION.json", {"status": "phase12_complete",
        "transport_calls": transport.count, "live_calls": transport.live_calls,
        "replayed_calls": transport.replayed_calls,
        "extractor": file_record(output / "assembled_feature_function.py"),
        "mapping": file_record(output / "expert_feature_mapping.yaml"), **allowance})
    return output


def phase3(output, phase12_dir, expert_stats, baseline_stats, baseline_description,
           *, client=None, replay_directory=None, allow_uncertain_retry=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = Path(phase12_dir)
    transport = DurableClient(client if client is not None else model_client(), output / "transport",
                              replay_directory=replay_directory, allow_uncertain_retry=allow_uncertain_retry)
    write_json(output / "CORRECTION_MANIFEST.json", {
        "schema_version": SCHEMA, "opportunities": 1, "current_task_outcomes_admitted": False,
        "phase12_manifest": file_record(source / "FORMATION_MANIFEST.json"),
        "expert_stats": file_record(expert_stats), "baseline_stats": file_record(baseline_stats),
        "baseline_description": file_record(baseline_description)})
    corrector = Phase3Orchestrator(
        phase12_run_dir=source, expert_stats_csv=expert_stats, baseline_stats_csv=baseline_stats,
        baseline_feature_description=baseline_description,
        evaluator_template_path=ROOT / "templates/template_phase3_evaluator_general.yaml",
        expert_template_path=ROOT / "templates/template_phase3_expert_correction.yaml",
        assembler_template_path=source / "prompt_templates.yaml",
        task_variables_path=source / "task_variables.yaml", llm_client=transport,
        output_dir=output, interactive=False, enable_assembler_web_search=True,
        reuse_unchanged_assembly=True)
    corrector.run()
    allowance = validate_mapping_allowance(output / "expert_feature_mapping.yaml")
    write_json(output / "COMPLETION.json", {"status": "one_correction_complete",
        "transport_calls": transport.count, "live_calls": transport.live_calls,
        "replayed_calls": transport.replayed_calls,
        "extractor": file_record(output / "assembled_feature_function.py"),
        "mapping": file_record(output / "expert_feature_mapping.yaml"), **allowance})
    return output

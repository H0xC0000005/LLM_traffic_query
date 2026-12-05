"""Recorded LLM roles for the independently enabled semantic mechanisms.

One request has one named purpose. Completed requests can be replayed exactly;
failed transports are not retried here. No learner or dataset is imported.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from .io_utils import load_yaml
from .llm import OpenAIResponsesClient
from .models import Message
from .parsing import parse_yaml_response
from .recording import RecordingClient


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def task_facts(profile_path):
    """Keep the factual task contract while giving each role its own evidence view."""
    profile = load_yaml(Path(profile_path))
    variables = profile["variables"]
    names = ("task_name", "general_prior", "scenario_prior", "input_schema", "output_schema",
             "feature_function_interface", "baseline_feature_semantics", "information_contract",
             "scenario_specification", "feature_function_specification", "implementation_prior",
             "scenario_instance", "provided_context_interface", "context_interface_version",
             "static_baseline_features")
    result = {key: variables[key] for key in names if key in variables}
    # Existing profile forbids outcome feedback to the original expert group.
    # Keep that original file intact; this derived view explicitly distinguishes roles.
    for key, value in list(result.items()):
        if isinstance(value, str):
            result[key] = re.sub(
                r"Experts receive\s+no target values, learner predictions or scores\.",
                "Only the development-revision controller receives admitted aggregate development results. "
                "Construction and synthesis receive no raw targets, predictions or scores.", value)
    return result


class SemanticLLM:
    def __init__(self, directory, profile_path, *, model="gpt-6.1-sol"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.facts = task_facts(profile_path)
        self.model = model

    def ask(self, name, instruction, payload, *, web=False):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("Use a stable safe request name")
        messages = [Message(role="system", content=instruction),
                    Message(role="user", content=json.dumps(
                        {"task_and_information_contract": self.facts, "request": payload},
                        ensure_ascii=False, sort_keys=True, allow_nan=False))]
        request = {"messages": [message.to_dict() for message in messages], "web": web,
                   "model": self.model, "reasoning_effort": "high", "max_output_tokens": 32768}
        digest = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        directory = self.directory / name
        completed = directory / "parsed_response.json"
        if completed.exists():
            old = json.loads((directory / "request.json").read_text(encoding="utf-8"))
            if old["sha256"] != digest:
                raise ValueError("Completed request name has different payload; preserve its history")
            return json.loads(completed.read_text(encoding="utf-8"))
        if directory.exists():
            raise RuntimeError("Unfinished API request is preserved; no automatic transport retry")
        directory.mkdir()
        write_json(directory / "request.json", {"sha256": digest, **request})
        client = OpenAIResponsesClient(model=self.model, model_meta="gpt5.1", reasoning_effort="high",
                                       max_output_tokens=32768, request_timeout_seconds=600,
                                       api_max_retries=0, store=False)
        client = RecordingClient(client, directory / "transport")
        result = client.generate(messages, tools=[{"type": "web_search"}] if web else None)
        parsed = parse_yaml_response(result.text)
        if not isinstance(parsed, dict):
            raise ValueError("A named semantic role must return a YAML mapping")
        write_json(completed, parsed)
        return parsed

    def propose(self, name, request, *, construction_enabled=False):
        from .development_revision import RevisionProposal
        instruction = """Act as the development-revision controller, with an opaque learner.
Use only the supplied task, baseline meanings, candidate and admitted evidence.
Reason about the next consequential question BEFORE its outcome is known.
The dedicated explicit-alternatives construction module is disabled for this role.
You still reason substantively: consider plausible explanations, choose one informative
intervention, state what is controlled and what results could warrant. A weak score
does not prove a topic is useless or identify its unique cause. You may repair a
realization, add/replace/retire a relationship or topic, or change a complete collection
if justified. Avoid merely generating another collection without a testable purpose.
Make one challenger request; prefer important unresolved semantic information beyond
the baseline. Existing components are not protected slots. Do not use row targets,
predictions, arbitrary learner queries, feature importance or architecture assumptions.
You have at most two proposal opportunities, including invalid/abandoned ones.
Return YAML ONLY with exactly these fields:
action: propose | retain | stop
concern: concrete unresolved problem
hypothesis: interpretable pre-outcome hypothesis
competing_explanations: [plausible explanations that remain possible]
intervention: precise requested semantic/measurement/collection change
controls: [what must stay fixed for this comparison]
gain_warrants: narrow conclusion if the tested complete collection improves
no_gain_warrants: narrow conclusion if it does not
scope: measurement | relationship | topic | collection
probes: []
reason: concise externally checkable rationale
For retain/stop, provide reason, scope: collection, arrays: [], and unused text: ''.
Never use null for arrays or scope. Do not force a change.
Use existing supplied computation/statistical evidence where sufficient. Do not
request a probe without a consequential question; the first implementation can
use existing evidence directly. Do not propose copying any unavailable archive.
"""
        if construction_enabled:
            instruction = instruction.replace(
                "The dedicated explicit-alternatives construction module is disabled for this role.",
                "An independent explicit-alternatives construction adapter will realize this request. "
                "It may check observation support and contrast credible realizations, but must preserve "
                "this prospective question and controls. It receives no numeric outcomes. "
                "Do not assume that observation support establishes downstream utility.")
        return RevisionProposal.from_dict(self.ask(name, instruction, request.to_dict()))

    def assess(self, name, request):
        from .development_revision import OutcomeAssessment
        instruction = """Interpret this completed matched development comparison.
Connect the outcome to the hypothesis written BEFORE the result. State what the
tested complete collection establishes and which explanations remain unresolved.
The numeric rule already supplies adoption/retention; do not change the objective,
threshold, seed, learner or allowance. One aggregate result cannot identify a
unique cause, universal topic value, statistical significance or generalization.
Reasoning should determine whether another consequential question remains.
Return YAML only: interpretation: <concise evidence-linked account>;
unresolved: [remaining uncertainties]; next_action: continue | stop;
unique_cause_established: false.
"""
        return OutcomeAssessment(**self.ask(name, instruction, request.to_dict()))

    def realization_plan(self, name, generation_request, *, construction_result=None, technical_issues=None):
        payload = generation_request.to_dict()
        if construction_result is not None:
            payload["selected_construction"] = construction_result
        if technical_issues is not None:
            payload["technical_issues"] = list(technical_issues)
        instruction = """Plan ONE concrete implementation of the requested feature intervention.
This is ordinary targeted plan generation, not the dedicated contrast-construction
module. Follow the prospective request without consulting any learner scores.
If selected_construction is supplied, realize that selected meaning and preserve
its support conditions; do not silently restore a rejected interpretation.
The new code will receive raw permitted frame, frozen parent's complete additions,
and a separate fit/transform cache. A deterministic assembler preserves parent
code. You may add, replace or remove any outputs/topics; preservation of unrelated
outputs is checked. No fixed width or topic count is required.
Keep a useful contribution distinct from existing baseline meanings. Use admitted
observations, correct units, honest missingness and train-fitted state. Never put
a direct same-row target value or its transformation into output; fit-only declared
target-derived state follows the existing contract. No building identity predictor.
Return YAML only with:
operation: add | replace | remove
summary: what changes and why
drop_features: [old names to remove completely]
declared_changed_features: [ALL old or new names intentionally changed/removed/added]
new_feature_blocks: list of new or replacement mapping blocks, each with expert_id,
  aspect, feature_group_name, feature_names, dimensions. Each dimension has name,
  semantic_meaning, unit, expected_scale. Do not repeat untouched old blocks.
topics: [final semantic responsibilities including retained ones]
feature_plan: include responsible_topic_application, computation_strategy,
  expected_outputs, and required_observables with the SAME information-contract
  fields as original plans (name, meaning, unit, source_fields, availability,
  state_kind, owner, fallback_if_missing, and explicit binding when caller context).
required_context: [] or a list containing common_calendar and/or common_weather.
Retained frozen parent requirements are handled by the assembler. New fixed
caller context is accessible as cache['provided_context']['calendar'/'weather'].
Declared context must match the admitted calendar/weather schema. A change of
reference or support that changes meaning must be described as such.
Web search is available only to resolve a material domain or interface uncertainty;
do not search when the supplied contract and ordinary domain knowledge suffice.
"""
        return self.ask(name, instruction, payload, web=True)

    def synthesize_delta(self, name, payload):
        instruction = """Implement exactly the selected feature plan as Python.
Return YAML only: change_code: | <complete code>; required_inputs: <the selected
plan's required_observables faithfully copied, with declared adaptations explained>;
implementation_notes: <brief meaning/state/fallback account>.
Define apply_feature_change(frame, parent_features, *, cache, mode,
label_col='meter_reading', exclude_building_id=True) returning a pandas DataFrame
containing the FULL final intended feature collection in supplied final_feature_names
order. parent_features is a COPY of the frozen parent's additions. Preserve every
unrelated feature's exact values, dtype and row/index. Add/drop/replace only declared
names. The runtime validates the full schema and unchanged columns.
Import only standard numerical modules, pandas and numpy. Do not read files,
network, environment variables, clocks, process state or dynamically import code.
Do not mutate frame or supplied caller context. The separate delta cache persists
fit_transform -> transform and starts fresh for inner/outer learner stages. Fit any
learned state on training rows only and reuse it unchanged in transform. Transform
contains no target; never refit from query rows or query-batch composition. Caches
already contain declared fixed calendar/weather context under provided_context.
NaN may honestly represent unavailable information; do not blanket-fill it with0.
No infinite outputs. For pure stateless calculations, identical outputs must not
depend on cache or batch ordering. Keep full-cohort runtime practical through
vectorized operations; avoid per-row loops over the full supplied context.
"""
        return self.ask(name, instruction, payload)

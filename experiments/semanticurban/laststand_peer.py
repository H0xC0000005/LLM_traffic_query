"""Resumable matched LLM-FE search using the unchanged native evolutionary core.

The adapter supplies a scene interface and common external evaluator.  It does
not replace the author's island buffer, program selection, prompt construction
or evaluator registration.  Import and plan inspection perform no API request.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.features import BASE_COLUMNS
from experiments.semanticurban.llmfe_providers import NATIVE_INSTRUCTION
from experiments.semanticurban.llmfe_run import PEER, SPECIFICATION, native_core, sample_body

SCHEMA = "semanticurban.laststand.peer-search.v1"
REPORT_BUDGETS = (1, 2, 4, 8)


class PeerPause(RuntimeError):
    """A pending candidate is retained when resources or a graceful stop defer it."""

    def __init__(self, message, *, not_dispatched=False):
        super().__init__(message)
        self.not_dispatched = not_dispatched


class PeerTransportFailure(RuntimeError):
    """Stop the batch after one transport failure; never churn through budgets."""
    def __init__(self, error_type, causes, *, locally_blocked=False):
        super().__init__(error_type)
        self.error_type = error_type
        self.causes = causes
        self.locally_blocked = locally_blocked


def sanitized_causes(error):
    result, seen = [], set()
    while error is not None and id(error) not in seen and len(result) < 12:
        seen.add(id(error))
        result.append({"error_type": type(error).__name__,
                       "errno": getattr(error, "errno", None),
                       "winerror": getattr(error, "winerror", None),
                       "http_status": getattr(error, "status_code", None)})
        error = error.__cause__ or error.__context__
    return result


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def native_source_pins():
    paths = [PEER / "llmfe" / name for name in
             ("buffer.py", "evaluator.py", "code_manipulation.py", "config.py")]
    paths += [PEER / "utils.py", *sorted((PEER / "prompts").glob("*.txt"))]
    return {str(path.relative_to(REPO)).replace("\\", "/"): file_sha256(path) for path in paths}


def validate_examples(examples, labels):
    frame = pd.DataFrame(examples, columns=BASE_COLUMNS)
    target = pd.Series(labels).reset_index(drop=True)
    if not 1 <= len(frame) <= 32 or len(frame) != len(target):
        raise ValueError("Use 1..32 aligned admitted TRAINING examples only.")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Prompt examples must be finite base-feature observations.")
    if not np.isin(target.to_numpy(), np.arange(1, 24)).all():
        raise ValueError("Prompt examples must use admitted nonignored class IDs.")
    return frame.reset_index(drop=True), target


class HistoricalPriorProvider:
    """Give peers exactly the frozen historical resources used by our recipe."""
    def __init__(self, provider, historical_cases):
        self.provider = provider
        self.prior = (
            "Shared frozen historical feature-engineering experience follows. "
            "These are prior development cases, not outcomes for this candidate.\n"
            + json.dumps(historical_cases, sort_keys=True, ensure_ascii=True) + "\n\n"
        )

    def __call__(self, prompt, context):
        return self.provider(self.prior + prompt, context)

    def provenance(self):
        return {"historical_prior_sha256": sha256(self.prior.encode()).hexdigest(),
                "provider": self.provider.provenance() if hasattr(self.provider, "provenance") else
                {"kind": type(self.provider).__name__}}


class BudgetedNativeProvider:
    """Preserve native text while using the shared budgeted Responses transport."""
    def __init__(self, directory, *, model="gpt-6.1-sol", stop_file=None, client_factory=None,
                 expected_first_payload_sha256=None):
        self.directory = Path(directory)
        self.model = model
        self.stop_file = Path(stop_file) if stop_file else None
        self.client_factory = client_factory
        self.expected_first_payload_sha256 = expected_first_payload_sha256
        self._client = None

    def provenance(self):
        return {"provider": "shared-budgeted-openai-responses", "model": self.model,
                "reasoning_effort": "high", "max_output_tokens": 32768,
                "timeout_seconds": 600, "sdk_automatic_retries": 0,
                "transport_retries": 0, "temperature": None, "store": False,
                "budget_file": os.environ.get("APROMPT_BUDGET_FILE"),
                "expected_first_payload_sha256": self.expected_first_payload_sha256}

    def __call__(self, prompt, context):
        from tests.auto_prompting.aprompt.api_budget import BudgetExceeded
        from tests.auto_prompting.aprompt.llm import OpenAIResponsesClient, StopRequested
        from tests.auto_prompting.aprompt.models import Message
        environment_stop = os.environ.get("APROMPT_STOP_FILE")
        if ((self.stop_file and self.stop_file.exists())
                or environment_stop and Path(environment_stop).exists()):
            raise PeerPause("Graceful stop before paid peer dispatch", not_dispatched=True)
        if not os.environ.get("APROMPT_BUDGET_FILE"):
            raise ValueError("Peer API requires the common study budget ledger.")
        payload = NATIVE_INSTRUCTION + prompt
        if (int(context["attempt"]) == 1 and self.expected_first_payload_sha256 is not None
                and sha256(payload.encode()).hexdigest() != self.expected_first_payload_sha256):
            raise ValueError("Recovery first payload differs from the preserved initial request; no API dispatch.")
        folder = self.directory / f"attempt-{int(context['attempt']):04d}"
        folder.mkdir(parents=True, exist_ok=True)
        request = {**self.provenance(), "context": context, "payload": payload,
                   "payload_sha256": sha256(payload.encode()).hexdigest()}
        request_path = folder / "request.json"
        if request_path.exists() and json.loads(request_path.read_text()) != request:
            raise ValueError("Do not change a preserved peer API payload.")
        atomic_json(request_path, request)
        if self._client is None:
            factory = self.client_factory or OpenAIResponsesClient
            self._client = factory(model=self.model, reasoning_effort="high", max_output_tokens=32768,
                                   request_timeout_seconds=600, api_max_retries=0, store=False)
        started = perf_counter()
        try:
            result = self._client.generate([Message(role="user", content=payload)])
        except (BudgetExceeded, StopRequested) as error:
            atomic_json(folder / "deferred.json", {"status": "not_dispatched", "error_type": type(error).__name__})
            raise PeerPause("Shared budget or stop deferred dispatch", not_dispatched=True) from error
        except Exception as error:
            causes = sanitized_causes(error)
            local = any(c.get("winerror") == 10013 or c.get("errno") in {10013, 11001}
                        for c in causes)
            atomic_json(folder / "failure.json", {"status": "transport_failed", "error_type": type(error).__name__,
                                                   "seconds": perf_counter() - started, "retry": False,
                                                   "causes": causes, "local_pre_http_evidence": local})
            raise PeerTransportFailure(type(error).__name__, causes, locally_blocked=local) from error
        raw = result.raw
        raw_value = raw.model_dump(mode="json") if hasattr(raw, "model_dump") else {
            "id": getattr(raw, "id", None), "model": getattr(raw, "model", None),
            "status": getattr(raw, "status", None), "output_text": result.text}
        atomic_json(folder / "response.json", raw_value)
        ledger = json.loads(Path(os.environ["APROMPT_BUDGET_FILE"]).read_text())
        accounting = next((r for r in ledger["requests"] if r.get("response_id") == getattr(raw, "id", None)), None)
        atomic_json(folder / "receipt.json", {"payload_sha256": request["payload_sha256"],
                    "response_sha256": file_sha256(folder / "response.json"),
                    "response_id": getattr(raw, "id", None), "request_id": getattr(raw, "_request_id", None),
                    "global_budget_request_id": accounting.get("request_id") if accounting else None,
                    "accounted_usd": accounting.get("accounted_usd") if accounting else None,
                    "seconds": perf_counter() - started})
        if getattr(raw, "status", None) != "completed" or not isinstance(result.text, str) or not result.text.strip():
            raise ValueError("Incomplete or empty paid peer response consumes its proposal attempt.")
        return result.text


class _Recorder:
    def register_function(self, function):
        pass


def _checkpoint(output, state):
    state["python_random_state"] = random.getstate()
    state["numpy_random_state"] = np.random.get_state()
    payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    digest = sha256(payload).hexdigest()
    relative = f"checkpoints/{digest}.pkl"
    checkpoint_path = output / relative
    if not checkpoint_path.exists():
        atomic_bytes(checkpoint_path, payload)
    atomic_json(output / "native_state_receipt.json", {
        "schema": SCHEMA, "state_sha256": digest, "state_file": relative,
        "next_attempt": state["next_attempt"], "pending": state.get("pending") is not None,
    })


def _restore(output):
    receipt = json.loads((output / "native_state_receipt.json").read_text())
    path = (output / receipt["state_file"]).resolve(strict=True)
    if not path.is_relative_to(output):
        raise ValueError("Search state pointer must remain inside its own output root.")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != receipt["state_sha256"]:
        raise ValueError("Trusted local native search checkpoint changed.")
    state = pickle.loads(payload)
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    return state


def _current_best(database, artifacts):
    score = max(database._best_score_per_island)
    if not math.isfinite(score):
        return None
    index = database._best_score_per_island.index(score)
    function = database._best_program_per_island[index]
    digest = sha256(str(function).encode()).hexdigest()
    artifact = artifacts[digest]
    return {"score": float(score), "function_sha256": digest,
            "source": artifact["source"], "source_sha256": artifact["source_sha256"],
            "evaluation": artifact["evaluation"]}


def _summary(output, state, contract, status):
    attempts = state["attempts"]
    curves = {}
    for budget in contract["report_budgets"]:
        if len(attempts) >= budget:
            row = attempts[budget - 1]
            prefix = attempts[:budget]
            curves[str(budget)] = {
                "generated_attempts": budget, "retained": row["best_after"],
                "new_evaluation_calls": sum(int(a.get("new_evaluation", False)) for a in prefix),
                "duplicate_reuses": sum(int(a.get("duplicate_reuse", False)) for a in prefix),
                "failed_attempts": sum(a["status"] != "passed" for a in prefix),
                "completed_new_fits": sum(int(a.get("evaluation", {}).get("completed_new_fits", 0))
                                          for a in prefix if not a.get("duplicate_reuse")),
                "note": "Reference bootstrap is separate; actual fit counts are in evaluation receipts.",
            }
    value = {"schema": SCHEMA, "status": status, "contract": contract,
             "attempts_consumed": len(attempts), "attempts": attempts,
             "budget_curves": curves, "bootstrap": state.get("bootstrap"),
             "best": _current_best(state["database"], state["artifacts"]),
             "budget_definition": "Fresh generated proposals including malformed, duplicate and failed attempts; base bootstrap separately accounted.",
             "prompt_training_example_pool": len(state["examples"]),
             "native_prompt_examples_per_request": min(10, len(state["examples"])),
             "labeled_examples_from": "fit role only; no validation examples",
             "native_sources": contract["native_sources"],
             "elapsed_active_seconds": state.get("elapsed_active_seconds", 0.0),
             "pause_reason": state.get("pause_reason"),
             "infrastructure_events": state.get("infrastructure_events", [])}
    atomic_json(output / "search.json", value)
    return value


def run_native_search(output, *, examples, labels, historical_cases, provider,
                      evaluate_candidate, provenance, search_seed=155,
                      max_generated_attempts=8, max_new_columns=32,
                      report_budgets=REPORT_BUDGETS, stop_file=None,
                      initial_native_state=None, initial_native_state_sha256=None,
                      bootstrap_reference=None):
    """Run/recover one native search; an evaluator callback owns actual model work.

    The callback takes (wrapped_source_path, evaluation_directory, context) and
    returns a JSON-safe receipt with status and, when passed, a finite score.
    A completed duplicate program reuses the same cohort/learner receipt while
    still consuming its new generated-attempt allowance.
    """
    examples, labels = validate_examples(examples, labels)
    if max_generated_attempts < 1 or max_new_columns < 1:
        raise ValueError("Positive frozen candidate and width limits are required.")
    report_budgets = tuple(sorted(set(map(int, report_budgets))))
    if not report_budgets or report_budgets[0] < 1 or report_budgets[-1] > max_generated_attempts:
        raise ValueError("Reported budgets must be positive prefixes of the frozen attempt allowance.")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    buffer, code, config, evaluator = native_core()
    settings = config.ExperienceBufferConfig()
    template = code.text_to_program(SPECIFICATION.read_text(encoding="utf-8").replace("[MAX_NEW_COLUMNS]", str(max_new_columns)))
    contract = {"schema": SCHEMA, "provenance": provenance, "search_seed": search_seed,
                "max_generated_attempts": max_generated_attempts, "max_new_columns": max_new_columns,
                "report_budgets": list(report_budgets), "experience_buffer_settings": asdict(settings),
                "examples_sha256": sha256(canonical({"x": examples.to_numpy().tolist(), "y": labels.tolist()}).encode()).hexdigest(),
                "historical_cases_sha256": sha256(canonical(historical_cases).encode()).hexdigest(),
                "initial_native_state": ({"path": str(Path(initial_native_state).resolve()), "sha256": initial_native_state_sha256}
                                         if initial_native_state else None),
                "provider": provider.provenance() if hasattr(provider, "provenance") else {"kind": type(provider).__name__},
                "native_sources": native_source_pins(), "adapter_sha256": file_sha256(Path(__file__)),
                "execution_adapter_sources": {
                    str(p.relative_to(REPO)).replace("\\", "/"): file_sha256(p)
                    for p in (Path(__file__).with_name("laststand_peer_worker.py"),
                              Path(__file__).with_name("laststand_peer_lock.py"),
                              Path(__file__).with_name("llmfe_adapter.py"),
                              Path(__file__).with_name("llmfe_providers.py"),
                              REPO / "tests/auto_prompting/aprompt/llm.py",
                              REPO / "tests/auto_prompting/aprompt/api_budget.py")},
                "specification_sha256": file_sha256(SPECIFICATION)}
    if (output / "contract.json").exists():
        if json.loads((output / "contract.json").read_text()) != contract:
            raise ValueError("Do not resume with changed sources, examples, history or search contract.")
        state = _restore(output)
    else:
        atomic_json(output / "contract.json", contract)
        if initial_native_state:
            payload = Path(initial_native_state).read_bytes()
            if sha256(payload).hexdigest() != initial_native_state_sha256:
                raise ValueError("Preserved initial native state changed.")
            state = pickle.loads(payload)
            if (state["next_attempt"] != 1 or state.get("pending") is not None or state["attempts"]
                    or len(state["artifacts"]) != 1 or not state["examples"].equals(examples)
                    or not state["labels"].equals(labels) or state["database"]._config != settings):
                raise ValueError("Recovery requires the matching zero-attempt pre-prompt native checkpoint.")
            if bootstrap_reference is not None:
                previous = state["bootstrap"]["evaluation"]
                if previous["score"] != bootstrap_reference["score"]:
                    raise ValueError("Bootstrap outcome changed during infrastructure recovery.")
                if previous.get("fit") and bootstrap_reference.get("fit"):
                    old_fit = json.loads(Path(previous["fit"]["path"]).read_text())
                    new_fit = json.loads(Path(bootstrap_reference["fit"]["path"]).read_text())
                    if old_fit["model"]["sha256"] != new_fit["model"]["sha256"]:
                        raise ValueError("Bootstrap model changed during infrastructure recovery.")
                state["previous_bootstrap"] = state["bootstrap"]
                state["bootstrap"] = {**state["bootstrap"], "evaluation": bootstrap_reference,
                                      "infrastructure_reuse": True}
                for artifact in state["artifacts"].values():
                    artifact["evaluation"] = bootstrap_reference
            random.setstate(state["python_random_state"])
            np.random.set_state(state["numpy_random_state"])
            state["recovery_initial_state"] = contract["initial_native_state"]
        else:
            random.seed(search_seed)
            np.random.seed(search_seed)
            database = buffer.ExperienceBuffer(settings, template, "modify_features",
                                               {name: name.replace("_", " ") for name in BASE_COLUMNS})
            state = {"database": database, "examples": examples, "labels": labels,
                     "next_attempt": 0, "pending": None, "attempts": [], "artifacts": {},
                     "elapsed_active_seconds": 0.0}
        _checkpoint(output, state)

    current = {}
    class CommonTaskSandbox(evaluator.Sandbox):
        def run(self, program, function_to_run, function_to_evolve, inputs, test_input, timeout_seconds, **kwargs):
            function_source = inputs[test_input]["_llmfe_candidate_function_source"]
            digest = sha256(function_source.encode()).hexdigest()
            attempt = current["attempt"]
            attempt_dir = output / ("bootstrap" if attempt == 0 else f"attempt-{attempt:04d}")
            attempt_dir.mkdir(parents=True, exist_ok=True)
            source = attempt_dir / "candidate.py"
            wrapped = "import numpy as np\n\n" + function_source + "\n"
            if source.exists() and source.read_text(encoding="utf-8") != wrapped:
                raise ValueError("Frozen candidate source changed on resume.")
            if not source.exists():
                source.write_text(wrapped, encoding="utf-8")
            duplicate = digest in state["artifacts"]
            receipt_path = attempt_dir / "evaluation.json"
            if duplicate:
                receipt = state["artifacts"][digest]["evaluation"]
            elif receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
            else:
                receipt = evaluate_candidate(source, attempt_dir / "evaluation", {
                    "attempt": attempt, "bootstrap": attempt == 0,
                    "function_sha256": digest, "source_sha256": file_sha256(source),
                    "max_new_columns": max_new_columns,
                })
                if receipt.get("status") in {"gracefully_paused", "resource_deferred"}:
                    raise PeerPause(receipt["status"])
                atomic_json(receipt_path, receipt)
            current.update({"evaluation": receipt, "duplicate_reuse": duplicate,
                            "new_evaluation": not duplicate and attempt != 0,
                            "function_sha256": digest, "source": str(source)})
            if receipt.get("status") != "passed" or not isinstance(receipt.get("score"), (int, float)) or not math.isfinite(receipt["score"]):
                return None, False
            state["artifacts"][digest] = {"source": str(source), "source_sha256": file_sha256(source), "evaluation": receipt}
            return (float(receipt["score"]), examples, labels), True

    engine = evaluator.Evaluator(state["database"], template, "modify_features", "evaluate",
                                 {"data": {"inputs": examples, "outputs": labels}},
                                 timeout_seconds=1, sandbox_class=CommonTaskSandbox)
    started = perf_counter()
    returned_summary = None
    def finish(status):
        nonlocal returned_summary
        returned_summary = _summary(output, state, contract, status)
        return returned_summary
    try:
        if stop_file and Path(stop_file).exists():
            return finish("gracefully_paused")
        if state["next_attempt"] == 0:
            current.clear()
            current["attempt"] = 0
            try:
                engine.analyse(template.get_function("modify_features").body, None, examples, labels, None, profiler=_Recorder())
            except PeerPause as pause:
                state["pause_reason"] = str(pause)
                return finish("gracefully_paused")
            if "evaluation" not in current or current["evaluation"].get("status") != "passed":
                raise ValueError("The pinned common base bootstrap must succeed before native evolution.")
            state["bootstrap"] = dict(current)
            state["next_attempt"] = 1
            _checkpoint(output, state)
        while state["next_attempt"] <= max_generated_attempts:
            if stop_file and Path(stop_file).exists():
                return finish("gracefully_paused")
            attempt = state["next_attempt"]
            directory = output / f"attempt-{attempt:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            if state["pending"] is None:
                previous_cwd = Path.cwd()
                try:
                    os.chdir(PEER)
                    prompt = state["database"].get_prompt()
                finally:
                    os.chdir(previous_cwd)
                (directory / "native_prompt.txt").write_text(prompt.code, encoding="utf-8")
                state["pending"] = prompt
                _checkpoint(output, state)
            prompt = state["pending"]
            raw_path = directory / "proposal.txt"
            marker = directory / "api_started.json"
            current.clear()
            current["attempt"] = attempt
            try:
                if raw_path.exists():
                    raw = raw_path.read_text(encoding="utf-8")
                elif marker.exists() and json.loads(marker.read_text()).get("state") not in {"deferred_before_dispatch", "local_pre_http_failure"}:
                    raise RuntimeError("Uncertain earlier API submission is consumed without an automatic retry.")
                else:
                    atomic_json(marker, {"attempt": attempt, "native_prompt_sha256": sha256(prompt.code.encode()).hexdigest(),
                                         "state": "dispatch_started"})
                    raw = provider(prompt.code, {"attempt": attempt, "candidate_limit": max_generated_attempts,
                                                "prompt_island": int(prompt.island_id)})
                    raw_path.write_text(raw, encoding="utf-8")
                body = sample_body(raw)
                engine.analyse(body, prompt.island_id, prompt.data_input, prompt.data_output,
                               prompt.version_generated, profiler=_Recorder())
                status = current.get("evaluation", {}).get("status", "rejected_by_native_evaluator")
            except PeerPause as pause:
                state["pause_reason"] = str(pause)
                if pause.not_dispatched:
                    atomic_json(marker, {"attempt": attempt, "native_prompt_sha256": sha256(prompt.code.encode()).hexdigest(),
                                         "state": "deferred_before_dispatch"})
                return finish("gracefully_paused")
            except PeerTransportFailure as error:
                event = {"attempt": attempt, "error_type": error.error_type,
                         "causes": error.causes, "local_pre_http_evidence": error.locally_blocked,
                         "method_budget_consumed": False,
                         "note": "Transport failure stops this execution; root decides explicit recovery and cost treatment."}
                state.setdefault("infrastructure_events", []).append(event)
                atomic_json(marker, {"attempt": attempt, "native_prompt_sha256": sha256(prompt.code.encode()).hexdigest(),
                                     "state": "local_pre_http_failure" if error.locally_blocked else "uncertain_transport_failed"})
                atomic_json(directory / "transport_failure.json", event)
                state["pause_reason"] = "transport_failure_requires_explicit_recovery"
                return finish("transport_blocked")
            except Exception as error:
                # API exceptions are sanitized by ResponsesProvider; store types
                # for other failures to avoid leaking credentials from strings.
                status = "provider_or_program_failure"
                current["error_type"] = type(error).__name__
            row = {**current, "attempt": attempt, "status": status,
                   "best_after": _current_best(state["database"], state["artifacts"])}
            atomic_json(directory / "attempt.json", row)
            state["attempts"].append(row)
            state.pop("pause_reason", None)
            state["pending"] = None
            state["next_attempt"] += 1
            _checkpoint(output, state)
            _summary(output, state, contract, "running")
        return finish("completed")
    finally:
        state["elapsed_active_seconds"] += perf_counter() - started
        _checkpoint(output, state)
        if (output / "search.json").exists():
            previous_status = json.loads((output / "search.json").read_text())["status"]
            refreshed = _summary(output, state, contract, previous_status)
            if returned_summary is not None:
                returned_summary.clear()
                returned_summary.update(refreshed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    if not args.run:
        print(json.dumps({"contract": contract, "native_sources": native_source_pins(),
                          "api_requests_started": False}, indent=2))
        return
    if not contract.get("released", False):
        raise ValueError("Root must freeze and release the common study ledger before peer execution.")
    run_from_contract(contract)


def make_contract(common_plan, historical_case_bank, output_root, *, search_seed,
                  learner_seed=155, released=False, prepare_wall_seconds=18*3600,
                  fit_wall_seconds=4*3600, score_wall_seconds=4*3600,
                  worker_memory_gib=28):
    """Freeze one of the three planned native searches without invoking an API."""
    common_plan, historical_case_bank = map(lambda p: Path(p).resolve(strict=True),
                                           (common_plan, historical_case_bank))
    return {"schema": SCHEMA, "released": bool(released),
            "common_plan": str(common_plan), "common_plan_sha256": file_sha256(common_plan),
            "historical_case_bank": str(historical_case_bank),
            "historical_case_bank_sha256": file_sha256(historical_case_bank),
            "output_root": str(Path(output_root).resolve()), "search_seed": int(search_seed),
            "learner_seed": int(learner_seed), "max_generated_attempts": 8,
            "report_budgets": list(REPORT_BUDGETS), "max_new_columns": 32,
            "model": "gpt-6.1-sol", "reasoning_effort": "high", "max_output_tokens": 32768,
            "api_timeout_seconds": 600, "api_retries": 0,
            "prepare_wall_seconds": float(prepare_wall_seconds),
            "fit_wall_seconds": float(fit_wall_seconds),
            "score_wall_seconds": float(score_wall_seconds),
            "worker_memory_gib": float(worker_memory_gib),
            "prompt_information_contract": "Native pool of <=32 labeled fit examples, at most10 sampled/request; no validation examples. Frozen historical bank is shared with strongest generation recipe.",
            "budget_accounting": "Generated attempts1/2/4/8; common base bootstrap separately reused and counted in total study accounting."}


def run_from_contract(contract):
    """Run one root-released search through the common full-cohort evaluator."""
    from experiments.semanticurban import laststand_eval as common
    from experiments.semanticurban.llmfe_adapter import execute_worker
    if not contract.get("released", False):
        raise ValueError("Freeze and release the common study ledger before peer execution.")
    if (contract.get("schema") != SCHEMA or contract.get("model", "gpt-6.1-sol") != "gpt-6.1-sol"
            or contract.get("reasoning_effort", "high") != "high"
            or contract.get("max_output_tokens", 32768) != 32768
            or contract.get("api_timeout_seconds", 600) != 600
            or contract.get("api_retries", 0) != 0):
        raise ValueError("Peer model and API settings must match the frozen study profile.")
    budget_file = os.environ.get("APROMPT_BUDGET_FILE")
    if not budget_file or not Path(budget_file).is_file() or not os.environ.get("APROMPT_USAGE_LOG"):
        raise ValueError("Configure the shared API ledger and usage log before creating a peer-search episode.")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("The approved OpenAI credential environment must exist before a peer episode; no value is logged.")
    common_plan_path = Path(contract["common_plan"]).resolve(strict=True)
    if file_sha256(common_plan_path) != contract["common_plan_sha256"]:
        raise ValueError("Pinned common evaluation plan changed.")
    common_plan = common.load_plan(common_plan_path)
    prior_path = Path(contract["historical_case_bank"]).resolve(strict=True)
    if file_sha256(prior_path) != contract["historical_case_bank_sha256"]:
        raise ValueError("Shared historical experience changed.")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    output = Path(contract["output_root"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    learner_seed = int(contract.get("learner_seed", 155))
    # A base reference must already exist: bootstrap never causes a hidden fit.
    base_receipt = reuse_common_base(common_plan, learner_seed)
    x, y, examples_receipt = prompt_examples(common_plan, limit=32)
    atomic_json(output / "training_examples_provenance.json", examples_receipt)
    provider = HistoricalPriorProvider(BudgetedNativeProvider(
        output / "provider", model=contract.get("model", "gpt-6.1-sol"),
        stop_file=common_plan.get("stop_file"),
        expected_first_payload_sha256=contract.get("expected_first_payload_sha256")), prior)

    def evaluate(source, directory, context):
        if context["bootstrap"]:
            return {**base_receipt, "source_sha256": context["source_sha256"], "bootstrap": True}
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / "common_result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["source_sha256"] != context["source_sha256"]:
                raise ValueError("Completed peer evaluation source changed.")
            return result
        request = {"common_plan": str(common_plan_path), "common_plan_sha256": file_sha256(common_plan_path),
                   "source": str(source), "source_sha256": context["source_sha256"],
                   "output_root": str(directory / "common"), "max_new_columns": context["max_new_columns"],
                   "learner_seed": learner_seed, "function_name": "modify_features",
                   "preparation_writer_lock": bool(contract.get("preparation_writer_lock", False)),
                   "preparation_lock_timeout_seconds": float(contract.get("prepare_wall_seconds", 18*3600))}
        limits = {"prepare": float(contract.get("prepare_wall_seconds", 18*3600)),
                  "fit": float(contract.get("fit_wall_seconds", 4*3600)),
                  "score": float(contract.get("score_wall_seconds", 4*3600)), "collect": 600.0}
        executions = []
        for stage in ("prepare", "fit", "score", "collect"):
            stage_root = directory / ("guarded-" + stage)
            previous = sorted(stage_root.glob("execution-*"))
            execution_dir = stage_root / f"execution-{len(previous) + 1:03d}"
            response = execution_dir / "response.json"
            command = [sys.executable, "-m", "experiments.semanticurban.laststand_peer_worker",
                       "--request", str(execution_dir / "request.json"), "--output", str(response),
                       "--stage", stage]
            already = (Path(request["output_root"]) / "stages" / (stage + ".json")).exists()
            allowance = 3.0 if stage == "collect" or already else float(contract.get("worker_memory_gib", 28))
            startup = contract.get("worker_startup_available_gib")
            startup_bytes = None if startup is None else int(min(float(startup), allowance + 8) * 2**30)
            execution = execute_worker(request, execution_dir, timeout_seconds=limits[stage],
                                       memory_limit_bytes=int(allowance * 2**30), worker_command=command,
                                       startup_available_bytes=startup_bytes)
            executions.append(execution)
            history = [{"path": str(p), **json.loads(p.read_text())}
                       for p in sorted(directory.glob("guarded-*/execution-*/execution.json"))]
            if execution["status"] in {"gracefully_paused", "resource_deferred"}:
                return {"status": execution["status"], "execution": execution, "execution_history": history}
            if execution["status"] != "passed":
                result = {**execution.get("response", {"status": execution["status"]}),
                          "source_sha256": context["source_sha256"], "execution": execution, "execution_history": history}
                atomic_json(result_path, result)
                return result
        result = {**executions[-1]["response"], "source_sha256": context["source_sha256"],
                  "execution": executions[-1], "execution_history": history}
        atomic_json(result_path, result)
        return result

    result = run_native_search(output / "search", examples=x, labels=y,
                               historical_cases=prior, provider=provider, evaluate_candidate=evaluate,
                               provenance={"common_plan": str(common_plan_path), "common_plan_sha256": file_sha256(common_plan_path),
                                           "manifest": common_plan["manifest"], "fit_points": common_plan["fit_points"],
                                           "score_points": common_plan["score_points"], "learner_seed": learner_seed,
                                           "preparation_writer_lock": bool(contract.get("preparation_writer_lock", False)),
                                           "historical_case_bank": str(prior_path), "historical_case_bank_sha256": file_sha256(prior_path),
                                           "example_provenance_sha256": file_sha256(output / "training_examples_provenance.json")},
                               search_seed=int(contract.get("search_seed", 155)),
                               max_generated_attempts=int(contract.get("max_generated_attempts", 8)),
                               max_new_columns=int(contract.get("max_new_columns", 32)),
                               report_budgets=contract.get("report_budgets", REPORT_BUDGETS),
                               stop_file=common_plan.get("stop_file"),
                               initial_native_state=contract.get("initial_native_state"),
                               initial_native_state_sha256=contract.get("initial_native_state_sha256"),
                               bootstrap_reference=base_receipt)
    return json.loads((output / "search" / "search.json").read_text())


def reuse_common_base(plan, seed):
    """Validate and reuse the exact matched base model's completed outcome."""
    from experiments.semanticurban import laststand_eval as common
    arm = next(a for a in plan["arms"] if a["kind"] == "base")
    folder = Path(plan["output_root"]) / "learner" / arm["id"] / f"seed-{seed}"
    fit_path, score_path = folder / "fit.json", folder / "score.json"
    fit, score = json.loads(fit_path.read_text()), json.loads(score_path.read_text())
    if (fit["plan_id"] != plan["plan_id"] or score["plan_id"] != plan["plan_id"]
            or fit["seed"] != seed or fit["fit_points"] != plan["fit_points"]
            or score["score_points"] != plan["score_points"] or fit["columns"] != list(BASE_COLUMNS)):
        raise ValueError("Bootstrap base reference differs from the matched cohort, learner or features.")
    common.checked(fit["model"])
    return {"status": "passed", "score": float(score["pooled"]["miou23"]),
            "completed_new_fits": 0, "reused_fit_count": 1, "base_only": True,
            "common_plan_id": plan["plan_id"], "common_arm": arm,
            "fit": {"path": str(fit_path), "sha256": file_sha256(fit_path)},
            "score_receipt": {"path": str(score_path), "sha256": file_sha256(score_path)},
            "underlying_fit_seconds": fit["fit_seconds"],
            "note": "Exact common base bootstrap reused; this does not erase its original training cost."}


def prompt_examples(plan, *, limit=32):
    """Read a deterministic pool of fit-role rows; never validation targets."""
    from experiments.semanticurban import laststand_eval as common
    from experiments.semanticurban.data import load_labels, load_scene
    manifest = json.loads(common.checked(plan["manifest"]).read_text())
    sizes = [len(row["point_indices"]) for row in manifest["fit"]]
    take = np.unique(np.linspace(0, sum(sizes) - 1, min(limit, sum(sizes)), dtype=int))
    cumulative = np.cumsum([0] + sizes)
    base_arm = common._base_arm()
    inputs, labels, provenance = [], [], []
    for index, row in enumerate(manifest["fit"]):
        selected = take[(take >= cumulative[index]) & (take < cumulative[index + 1])] - cumulative[index]
        if not len(selected):
            continue
        common.check_stop(plan)
        scene = load_scene(plan["dataset_root"], row["scene_id"])
        ids = np.asarray(row["point_indices"], dtype="<i8")
        matrix, receipt = common.materialize_page(plan, base_arm, "fit", row, scene=scene)
        target = load_labels(plan["dataset_root"], scene)[ids[selected]]
        inputs.extend(matrix[selected].astype(float).tolist())
        labels.extend(target.astype(int).tolist())
        provenance.append({"scene_id": row["scene_id"], "role": "fit",
                           "query_ids": ids[selected].tolist(), "base_page": receipt["path"],
                           "base_page_sha256": file_sha256(receipt["path"]),
                           "targets_sha256": common.array_hash(target)})
    return inputs, labels, {"role": "fit", "examples": len(inputs), "selection": "deterministic equally spaced global fit positions",
                            "manifest": plan["manifest"], "records": provenance,
                            "validation_targets_opened": False}


if __name__ == "__main__":
    main()

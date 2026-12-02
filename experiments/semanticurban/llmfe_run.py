"""Plan or run bounded, scene-aware LLM-FE with an injectable offline provider.

No API client is selected by this entry point. A supplied provider is trusted
caller code; live submissions require their separately approved run contract.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import textwrap
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.features import BASE_COLUMNS
from experiments.semanticurban.llmfe_adapter import checked_page, checked_prepared, execute_worker, prepare_data, resource_guard, selected_plan, write_json


SPECIFICATION = Path(__file__).with_name("specs") / "llmfe_scene.py.txt"
PEER = REPO / "tests/energy_prediction/LLMFE"


def sample_body(source):
    source = textwrap.dedent(source).strip()
    if source.startswith("```"):
        source = "\n".join(source.splitlines()[1:-1])
    if source.lstrip().startswith("def "):
        tree = ast.parse(source)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise ValueError("Return one modify_features function with imports inside its body.")
        function = tree.body[0]
        if function.name.split("_v")[0] != "modify_features":
            raise ValueError("Expected modify_features function.")
        source = "\n".join(source.splitlines()[function.body[0].lineno-1:function.end_lineno])
        # The native engine trims an indented body, not a function header.
    elif source:
        source = "\n".join("    "+line for line in source.splitlines())
    ast.parse("def check(xyz,rgb,intensity,query_indices,cache=None):\n"+source)
    return source+"\n"


class PrewrittenProvider:
    def __init__(self, files):
        self.files = iter(map(Path, files))

    def __call__(self, prompt, context):
        return next(self.files).read_text(encoding="utf-8")


def native_core():
    if str(PEER) not in sys.path:
        sys.path.insert(0, str(PEER))
    try:
        from llmfe import buffer, code_manipulation, config, evaluator
    except ImportError as error:
        raise RuntimeError("This interpreter needs native core NumPy/pandas/scipy/absl; the optional TensorBoard profiler is not required.") from error
    return buffer, code_manipulation, config, evaluator


def training_examples(prepared):
    records = [record for record in prepared["records"] if record["role"] == "fit"]
    parts, labels = [], []
    for record in records:
        page = checked_page(record)
        parts.append(page["base"])
        labels.append(page["labels"])
    x, y = np.vstack(parts), np.concatenate(labels)
    take = np.linspace(0, len(y)-1, min(32, len(y)), dtype=int)
    return pd.DataFrame(x[take], columns=BASE_COLUMNS), pd.Series(y[take])


def run_search(prepared_path, output, *, candidate_limit, provider, timeout_seconds=60, memory_limit_bytes=3*2**30, max_new_columns=32, seed=155):
    """All attempts, including bootstrap/rejections/timeouts, consume the limit."""
    if candidate_limit < 1 or max_new_columns < 1:
        raise ValueError("Candidate allowance and feature cap must be positive.")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    prepared_path = Path(prepared_path).resolve()
    prepared_hash = file_sha256(prepared_path)
    prepared = checked_prepared(prepared_path, prepared_hash)
    examples, labels = training_examples(prepared)
    buffer, code, config, evaluator = native_core()
    random.seed(seed)
    np.random.seed(seed)
    specification = SPECIFICATION.read_text(encoding="utf-8").replace("[MAX_NEW_COLUMNS]", str(max_new_columns))
    template = code.text_to_program(specification)
    buffer_settings = config.ExperienceBufferConfig()
    database = buffer.ExperienceBuffer(buffer_settings, template, "modify_features", {name: name.replace("_", " ") for name in BASE_COLUMNS})
    evaluations = []
    calls = []
    current_attempt = 0

    class Recorder:
        def register_function(self, function):
            # Native buffer attaches training examples inside its profiler branch.
            pass

    class IsolatedSandbox(evaluator.Sandbox):
        def run(self, program, function_to_run, function_to_evolve, inputs, test_input, timeout_seconds, **kwargs):
            state = inputs[test_input]
            attempt = current_attempt
            source_path = output / f"candidate-{attempt:04d}.py"
            source_path.write_bytes(state["_llmfe_candidate_function_source"].encode("utf-8"))
            request = {"prepared": str(prepared_path), "prepared_sha256": prepared_hash,
                       "candidate_source": str(source_path), "candidate_sha256": file_sha256(source_path), "max_new_columns": max_new_columns}
            result = execute_worker(request, output/f"attempt-{attempt:04d}", timeout_seconds=timeout_seconds, memory_limit_bytes=memory_limit_bytes)
            calls.append({"source": str(source_path), "source_sha256": request["candidate_sha256"], **result})
            if result["status"] == "passed":
                return (result["response"]["score"], examples, labels), True
            return None, False

    engine = evaluator.Evaluator(database, template, "modify_features", "evaluate", {"data": {"inputs": examples, "outputs": labels}}, timeout_seconds=timeout_seconds, sandbox_class=IsolatedSandbox)
    started = perf_counter()
    for attempt in range(1, candidate_limit+1):
        current_attempt = attempt
        prompt = None
        if attempt == 1:
            body = template.get_function("modify_features").body
        else:
            if not any(score > -float("inf") for score in database._best_score_per_island):
                break
            previous_cwd = Path.cwd()
            try:
                os.chdir(PEER)
                prompt = database.get_prompt()
            finally:
                os.chdir(previous_cwd)
            (output/f"prompt-{attempt:04d}.txt").write_text(prompt.code, encoding="utf-8")
            try:
                raw = provider(prompt.code, {"attempt": attempt, "candidate_limit": candidate_limit, "prompt_island": int(prompt.island_id)})
                (output/f"proposal-{attempt:04d}.txt").write_text(raw, encoding="utf-8")
                body = sample_body(raw)
            except StopIteration:
                break
            except Exception as error:
                evaluations.append({"attempt": attempt, "status": "provider_or_syntax_error", "error": str(error)})
                with (output/"attempts.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(evaluations[-1], allow_nan=False)+"\n")
                continue
        before = len(calls)
        try:
            engine.analyse(body, None if prompt is None else prompt.island_id,
                           examples if prompt is None else prompt.data_input,
                           labels if prompt is None else prompt.data_output,
                           None if prompt is None else prompt.version_generated, profiler=Recorder())
            result = calls[-1] if len(calls) > before else {"status": "rejected_by_native_evaluator"}
        except Exception as error:
            result = {"status": "native_syntax_error", "error": str(error)}
        evaluations.append({"attempt": attempt, "bootstrap": prompt is None, **result})
        with (output/"attempts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(evaluations[-1], allow_nan=False)+"\n")
        if result["status"] == "resource_deferred":
            break
    best_score = max(database._best_score_per_island)
    best = None
    if np.isfinite(best_score):
        index = database._best_score_per_island.index(best_score)
        function = database._best_program_per_island[index]
        function_hash = sha256(str(function).encode()).hexdigest()
        selected = next(call for call in calls if call["source_sha256"] == function_hash)
        frozen = output/"frozen_candidate.py"
        frozen.write_text("import numpy as np\n\n"+str(function)+"\nextract_expert_features = modify_features\n", encoding="utf-8")
        width = selected["response"]["new_columns"]
        names = [f"llmfe_{index:03d}" for index in range(width)]
        mapping = [{"expert": "llmfe", "feature_indices": {"start": 0, "end": width}, "feature_names": names}] if width else []
        write_json(output/"frozen_mapping.json", mapping)
        best = {"score": best_score, "source": str(frozen), "source_sha256": file_sha256(frozen), "mapping": str(output/"frozen_mapping.json"), "mapping_sha256":file_sha256(output/"frozen_mapping.json"), "new_columns": width, "no_additions": width == 0, "worker": selected}
    final_status = "resource_deferred" if evaluations and evaluations[-1]["status"] == "resource_deferred" else ("completed" if best is not None else "no_valid_candidate")
    result = {"status": final_status, "scope": "development peer search; no official-test evaluation", "candidate_limit": candidate_limit,
              "budget_definition": "all proposal attempts including the zero-addition bootstrap, failures and timeouts", "attempts_consumed": len(evaluations), "rf_worker_calls": len(calls), "attempts": evaluations,
              "prepared": str(prepared_path), "prepared_sha256": prepared_hash, "best": best,
              "training_prompt_examples": len(examples), "prompt_labels_from": "fit records only", "score": "pooled mIoU23, absent classes contribute zero", "elapsed_seconds": perf_counter()-started,
              "provider": {"module": getattr(provider, "__module__", None), "name": getattr(provider, "__qualname__", type(provider).__qualname__)},
              "provider_settings": provider.provenance() if hasattr(provider,"provenance") else None,
              "experience_buffer_settings": asdict(buffer_settings),
              "native_sources": {str(path.relative_to(REPO)): file_sha256(path) for path in [PEER/"llmfe/evaluator.py", PEER/"llmfe/buffer.py", PEER/"llmfe/code_manipulation.py",PEER/"llmfe/config.py",PEER/"utils.py",*sorted((PEER/"prompts").glob("*.txt"))]},
              "adapter_sources": {path.name: file_sha256(path) for path in [Path(__file__), Path(__file__).with_name("llmfe_adapter.py"), Path(__file__).with_name("llmfe_worker.py"),Path(__file__).with_name("llmfe_providers.py"), SPECIFICATION]},
              "common_sources": {name:file_sha256(Path(__file__).with_name(name)) for name in ["data.py","features.py","feature_cache.py","run_validation_scale.py","run_specialist_pilot.py"]}}
    write_json(output/"search.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sample-manifest", type=Path, required=True)
    parser.add_argument("--sample-manifest-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-scenes", type=int, default=1)
    parser.add_argument("--score-scenes", type=int, default=1)
    parser.add_argument("--points-per-scene", type=int, default=128)
    parser.add_argument("--candidate-limit", type=int, default=2)
    parser.add_argument("--candidate-file", type=Path, action="append", default=[])
    parser.add_argument("--provider", help="Explicit openai-responses or trusted module:callable; default is local prewritten files, no API")
    parser.add_argument("--llm-model",default="gpt-6.1-sol")
    parser.add_argument("--llm-reasoning",default="high")
    parser.add_argument("--llm-max-output-tokens",type=int,default=32768)
    parser.add_argument("--llm-timeout-seconds",type=float,default=120)
    parser.add_argument("--llm-max-retries",type=int,default=1)
    parser.add_argument("--max-new-columns", type=int, default=32)
    parser.add_argument("--worker-timeout-seconds", type=float, default=60)
    parser.add_argument("--worker-memory-gib", type=float, default=3)
    parser.add_argument("--seed", type=int, default=155)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if min(args.candidate_limit, args.max_new_columns, args.worker_timeout_seconds, args.worker_memory_gib) <= 0:
        parser.error("Candidate, feature, wall-time and memory allowances must be positive.")
    selection = selected_plan(args.dataset_root, args.sample_manifest, args.sample_manifest_sha256,
                              fit_scenes=args.fit_scenes, score_scenes=args.score_scenes, points_per_scene=args.points_per_scene, seed=args.seed)
    resources = {"available_memory_bytes": psutil.virtual_memory().available, "cpu_logical": psutil.cpu_count()}
    plan = {"selection": selection, "resources": resources, "candidate_limit": args.candidate_limit, "worker_timeout_seconds": args.worker_timeout_seconds, "worker_memory_gib": args.worker_memory_gib,
            "provider": args.provider or "prewritten-files", "candidate_files": [str(path.resolve()) for path in args.candidate_file], "python": sys.executable,
            "argv": sys.argv, "checkout": str(REPO), "branch": subprocess.check_output(["git","branch","--show-current"],cwd=REPO,text=True).strip(),
            "head": subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
            "output": str(args.output_dir.resolve()), "total_max_worker_seconds": args.candidate_limit*args.worker_timeout_seconds, "bootstrap_included_in_limit": True, "no_api_client_selected_by_default": True}
    plan["memory_headroom"] = resource_guard(int(args.worker_memory_gib*2**30))
    if args.provider == "openai-responses":
        plan["selected_api_settings"] = {"model":args.llm_model,"reasoning_effort":args.llm_reasoning,"max_output_tokens":args.llm_max_output_tokens,
                                         "timeout_seconds":args.llm_timeout_seconds,"max_retries":args.llm_max_retries,"sdk_automatic_retries":0}
    if not args.run:
        print(json.dumps(plan, indent=2))
        return
    if args.output_dir.exists():
        raise FileExistsError("Use a distinct, new run directory; existing outputs are preserved.")
    if selection["estimated_context_working_bytes"] > args.worker_memory_gib*2**30:
        raise ValueError("Resolved context estimate exceeds the selected worker memory allowance.")
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir/"plan.json", plan)
    headroom = resource_guard(int(args.worker_memory_gib*2**30))
    if not headroom["can_start"]:
        deferred = {"status":"resource_deferred","stage":"before_preparation","resources":headroom,"settings_changed":False}
        write_json(args.output_dir/"run_status.json",deferred)
        print(json.dumps(deferred))
        return
    preparation_started = perf_counter()
    prepared = prepare_data(selection, args.output_dir/"prepared")
    write_json(args.output_dir/"preparation.json", {"elapsed_seconds":perf_counter()-preparation_started,"prepared":str(prepared),"prepared_sha256":file_sha256(prepared)})
    provider = PrewrittenProvider(args.candidate_file)
    if args.provider == "openai-responses":
        from experiments.semanticurban.llmfe_providers import make_responses_provider
        provider = make_responses_provider(model=args.llm_model,reasoning_effort=args.llm_reasoning,max_output_tokens=args.llm_max_output_tokens,
                                           timeout_seconds=args.llm_timeout_seconds,max_retries=args.llm_max_retries,usage_log=args.output_dir/"search/provider_usage.jsonl")
    elif args.provider:
        module, name = args.provider.split(":", 1)
        provider = getattr(importlib.import_module(module), name)
    result = run_search(prepared, args.output_dir/"search", candidate_limit=args.candidate_limit, provider=provider,
                        timeout_seconds=args.worker_timeout_seconds, memory_limit_bytes=int(args.worker_memory_gib*2**30), max_new_columns=args.max_new_columns, seed=args.seed)
    write_json(args.output_dir/"run_status.json",{"status":result["status"],"report":str(args.output_dir/"search/search.json")})
    print(json.dumps({"status": result["status"], "attempts_consumed": result["attempts_consumed"], "report": str(args.output_dir/"search/search.json")}))


if __name__ == "__main__":
    main()
